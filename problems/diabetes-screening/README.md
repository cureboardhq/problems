# Find raised blood sugar without measuring blood sugar

Many people with diabetes do not know they have it, and the blood test that confirms it is not run on everyone. What a nurse measures in ten minutes, age, weight, waist, blood pressure, plus the cheap cholesterol panel, might be enough to say who should be tested. The CDC's national survey measures all of it, and the HbA1c, on a fresh sample of the United States every two years. No blood sugar measurement and no diabetes question is given as a feature, and you train on three cycles and are scored on the next one, which is what a screening score faces once it is deployed.

**Task.** Train on the 2011-2016 survey cycles (15,613 adults), predict which of the 5,018 adults of the 2017-2018 cycle have an HbA1c of 6.5% or more.

**Kind.** Transfer: train on one source, score on another.

**Data.** [NHANES 2011-2018 (CDC)](https://wwwn.cdc.gov/nchs/nhanes/), public domain (a work of the US government, National Center for Health Statistics). Please cite: Centers for Disease Control and Prevention, National Center for Health Statistics, National Health and Nutrition Examination Survey, cycles 2011-2012 to 2017-2018.

`python problems/diabetes-screening/prepare.py data/diabetes-screening` downloads the data from its official source and
builds the arrays the scorer uses:

Train: the 2011-2012, 2013-2014 and 2015-2016 survey cycles. Test: the 2017-2018 cycle. One row per
adult (20 and over) whose blood was tested for HbA1c. X_*.npy: float32, people x 17 columns: age, sex,
family income ratio, body measures (weight, height, body mass index, waist), the average of the
measured blood pressures, total cholesterol and HDL cholesterol, and one 0/1 column per
race-and-ethnicity group. NaN when a measurement is missing. features.txt names the columns.
y_*.npy: 1 if HbA1c (average blood sugar over the past months) is 6.5% or more, the diagnostic
threshold for diabetes, 0 if below. No blood sugar measurement and no diabetes question is used as a
feature. People already treated for diabetes are kept, so some positives are treated cases.
ids_*.txt: cycle and the survey's own person number.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, features):
    # X_train: 2011-2016 cycles, X_test: the 2017-2018 cycle
    # X_*: adults x 17 columns (age, sex, body, blood pressure, lipids)
    # y_train: 1 HbA1c of 6.5% or more, 0 below
    return scores  # one per adult, higher = more likely raised
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py diabetes-screening <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** People already treated for diabetes are in the data, and treatment pushes their HbA1c back under the threshold, so some positives look healthy. The survey also carries sampling weights, which the arrays do not: the honest reading of any score here is for this sample, not for the country.
