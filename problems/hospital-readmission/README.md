# Predict who comes back to hospital within a month

A patient readmitted within a month usually left with something unfinished: a dose not settled, a follow-up not booked, a problem not explained. US hospitals are penalised for those readmissions, so predicting them is one of the most deployed uses of hospital data, and one of the hardest to do well. This file holds ten years of inpatient stays of people with diabetes across 130 hospitals, with what was done during the stay. One patient in eleven comes back within 30 days.

**Task.** Train on 55,992 patients, predict which of 13,998 others were admitted again within 30 days of leaving.

**Kind.** Beat: beat the best score on the board.

**Data.** [Diabetes 130-US hospitals, 1999-2008 (UCI)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository, CC BY 4.0. Please cite: Strack et al., Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records, BioMed Research International 2014.

`python problems/hospital-readmission/prepare.py data/hospital-readmission` downloads the data from its official source and
builds the arrays the scorer uses:

One row per patient: their first stay in the file, so nobody appears twice. Stays that ended in death
or in hospice care are left out (those patients cannot come back). X_*.npy: float32, patients x
columns: how long the stay was, how many lab tests, procedures and drugs, earlier visits, the number
of diagnoses, age (middle of the ten-year band), then one 0/1 column per value of every categorical
field (admission and discharge codes, speciality, the two sugar tests, the 23 diabetes drugs, whether
the treatment changed) and one per chapter of the ICD-9 code of the three recorded diagnoses.
features.txt names the columns. y_*.npy: 1 the patient was admitted again within 30 days, 0 not.
Split (split.csv, frozen): 20% of the readmitted and 20% of the others, drawn once.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, features):
    # X_*: patients x 266 columns (stay, tests, drugs, diagnoses, codes)
    # y_train: 1 readmitted within 30 days, 0 not
    return scores  # one per patient, higher = more likely readmitted
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py hospital-readmission <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The columns that carry most of the signal are the earlier visits (inpatient, emergency, outpatient in the past year) and the discharge code. Try the problem with those three alone, then see what the other 263 columns add.
