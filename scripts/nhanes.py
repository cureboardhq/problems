"""NHANES (the CDC's national health survey) joined to the NCHS linked mortality files, shared by the
mortality problems. The survey publishes one file per subject and per two-year cycle; the mortality
files say, for each participant, whether they had died by the end of 2019 and how many months after
their examination.

Used by problems/mortality-5y and problems/mortality-5y-transfer: the columns are built the same way
for both, so a model written for one runs on the other.
"""
import pathlib

import numpy as np
import pandas as pd

from common import download

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
MORTALITY = "https://ftp.cdc.gov/pub/HEALTH_STATISTICS/NCHS/datalinkage/linked_mortality/NHANES_{}_{}_MORT_2019_PUBLIC.dat"
# The examination cycles with both a full laboratory panel and five years of mortality follow-up.
CYCLES = [("2005", "2006", "D"), ("2007", "2008", "E"), ("2009", "2010", "F"),
          ("2011", "2012", "G"), ("2013", "2014", "H")]
FILES = ["DEMO", "BMX", "BPX", "BIOPRO", "CBC", "SMQ"]
RACES = {1: "Mexican American", 2: "other Hispanic", 3: "white", 4: "black", 5: "other race"}
# The columns built by hand, before the laboratory panel.
DERIVED = ["age (years)", "woman", "family income to poverty ratio", "education (1 to 5)",
           "weight (kg)", "height (cm)", "body mass index", "waist (cm)",
           "systolic blood pressure (mmHg)", "diastolic blood pressure (mmHg)",
           "smoked 100 cigarettes in life", "smokes now"] + [f"race: {name}" for name in RACES.values()]
# What the survey's own codes mean, for features.txt. A code missing here keeps its code as a name.
LABELS = {
    "LBXSAL": "albumin (g/dL)", "LBXSAPSI": "alkaline phosphatase (U/L)", "LBXSASSI": "AST (U/L)",
    "LBXSATSI": "ALT (U/L)", "LBXSBU": "blood urea nitrogen (mg/dL)", "LBXSC3SI": "bicarbonate (mmol/L)",
    "LBXSCA": "calcium (mg/dL)", "LBXSCH": "cholesterol (mg/dL)", "LBXSCK": "creatine phosphokinase (IU/L)",
    "LBXSCLSI": "chloride (mmol/L)", "LBXSCR": "creatinine (mg/dL)", "LBXSGB": "globulin (g/dL)",
    "LBXSGL": "glucose (mg/dL)", "LBXSGTSI": "gamma glutamyl transferase (U/L)", "LBXSIR": "iron (ug/dL)",
    "LBXSKSI": "potassium (mmol/L)", "LBXSLDSI": "lactate dehydrogenase (U/L)", "LBXSNASI": "sodium (mmol/L)",
    "LBXSOSSI": "osmolality (mmol/kg)", "LBXSPH": "phosphorus (mg/dL)", "LBXSTB": "total bilirubin (mg/dL)",
    "LBXSTP": "total protein (g/dL)", "LBXSTR": "triglycerides (mg/dL)", "LBXSUA": "uric acid (mg/dL)",
    "LBXWBCSI": "white blood cells (1000/uL)", "LBXLYPCT": "lymphocytes (%)", "LBXMOPCT": "monocytes (%)",
    "LBXNEPCT": "neutrophils (%)", "LBXEOPCT": "eosinophils (%)", "LBXBAPCT": "basophils (%)",
    "LBDLYMNO": "lymphocytes (1000/uL)", "LBDMONO": "monocytes (1000/uL)", "LBDNENO": "neutrophils (1000/uL)",
    "LBDEONO": "eosinophils (1000/uL)", "LBDBANO": "basophils (1000/uL)", "LBXRBCSI": "red blood cells (million/uL)",
    "LBXHGB": "haemoglobin (g/dL)", "LBXHCT": "haematocrit (%)", "LBXMCVSI": "mean cell volume (fL)",
    "LBXMCHSI": "mean cell haemoglobin (pg)", "LBXMC": "mean cell haemoglobin concentration (g/dL)",
    "LBXRDW": "red cell distribution width (%)", "LBXPLTSI": "platelets (1000/uL)",
    "LBXMPSI": "mean platelet volume (fL)",
}
MONTHS = 60  # five years


def read_mortality(raw, first, second):
    """{person number: (died, months from the examination)} for one cycle, eligible adults only.
    Fixed-width public file: person number in columns 1-6, eligibility in 15, death in 16, the months
    since the interview in 43-45 and the months since the examination in 46-48. Those last two are
    written left-aligned in their three columns and run into each other when both are three digits,
    so they are read by position, never by splitting on spaces."""
    path = download(MORTALITY.format(first, second), raw / f"mort_{first}.dat")
    out = {}
    for line in path.read_text().replace("\r", "").splitlines():
        if line[14] != "1":  # not eligible for the mortality follow-up (under 18 at the interview)
            continue
        months = line[45:48].strip()
        if not months.isdigit():  # no examination, so no follow-up from one
            continue
        out[int(line[0:6])] = (line[15] == "1", int(months))
    return out


def read_cycle(raw, first, second, letter):
    """One cycle as a table indexed by person number: the columns of DERIVED, then every laboratory
    column of the biochemistry and blood count files, under the survey's own codes."""
    tables = []
    for name in FILES:
        path = download(f"{BASE}/{first}/DataFiles/{name}_{letter}.xpt", raw / f"{name}_{letter}.xpt")
        tables.append(pd.read_sas(path, format="xport").set_index("SEQN"))
    demo, bmx, bpx, biopro, cbc, smq = tables
    table = demo.join([bmx, bpx, smq], how="outer")
    table = table[table.RIDAGEYR >= 20]
    systolic = table[[f"BPXSY{i}" for i in (1, 2, 3, 4) if f"BPXSY{i}" in table]].mean(axis=1)
    diastolic = table[[f"BPXDI{i}" for i in (1, 2, 3, 4) if f"BPXDI{i}" in table]].mean(axis=1)
    diastolic = diastolic.where(diastolic > 0)  # a diastolic of 0 means the beat was not heard
    built = pd.DataFrame({
        "age (years)": table.RIDAGEYR,
        "woman": (table.RIAGENDR == 2).astype(float),
        "family income to poverty ratio": table.INDFMPIR,
        "education (1 to 5)": table.DMDEDUC2.where(table.DMDEDUC2 <= 5),
        "weight (kg)": table.BMXWT,
        "height (cm)": table.BMXHT,
        "body mass index": table.BMXBMI,
        "waist (cm)": table.BMXWAIST,
        "systolic blood pressure (mmHg)": systolic,
        "diastolic blood pressure (mmHg)": diastolic,
        "smoked 100 cigarettes in life": (table.SMQ020 == 1).astype(float).where(table.SMQ020.isin([1, 2])),
        "smokes now": table.SMQ040.isin([1, 2]).astype(float).where(table.SMQ040.isin([1, 2, 3]))
        if "SMQ040" in table else np.nan,
    }, index=table.index)
    for code, name in RACES.items():
        built[f"race: {name}"] = (table.RIDRETH1 == code).astype(float)
    labs = biopro.join(cbc, how="outer")
    labs = labs[[c for c in labs.columns if c.startswith(("LBX", "LBD")) and not c.endswith("LC")]]
    return built.join(labs, how="left")


def build(raw, cycles):
    """(ids, X, y, column names) for a list of cycles: one row per examined adult with a known
    five-year outcome. y: 1 if the person died within five years of the examination, 0 if alive then.
    People lost from the follow-up before five years are left out. ids: "<first year>:<person number>".
    The laboratory columns kept are the ones measured in every cycle of CYCLES, so the columns are the
    same whatever the cycles asked for here."""
    tables = {letter: read_cycle(raw, first, second, letter) for first, second, letter in CYCLES}
    common = sorted(set.intersection(*(set(t.columns) for t in tables.values())) - set(DERIVED))
    columns = DERIVED + [LABELS.get(code, code) for code in common]
    ids, rows, labels = [], [], []
    for first, second, letter in cycles:
        table, deaths = tables[letter], read_mortality(raw, first, second)
        kept = 0
        for person, record in table[DERIVED + common].iterrows():
            outcome = deaths.get(int(person))
            if outcome is None:
                continue
            died, months = outcome
            if died and months > MONTHS:
                died = False  # died later than five years: alive at five years
            elif not died and months < MONTHS:
                continue  # last news before five years, outcome unknown
            ids.append(f"{first}:{int(person)}")
            rows.append(record.to_numpy(dtype=np.float32))
            labels.append(int(died))
            kept += 1
        print(f"  {first}-{second}: {kept} adults, {sum(labels[-kept:])} died within five years", flush=True)
    return ids, np.vstack(rows), np.array(labels, dtype=np.int64), columns
