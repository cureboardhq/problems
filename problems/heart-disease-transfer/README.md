# Spot narrowed heart arteries in hospitals the model has never seen

The Cleveland Clinic table is one of the most studied datasets in machine learning, and nearly every published score comes from a random split of those 303 patients. The same study also collected patients in Budapest, in Zurich and Basel, and at a veterans' hospital in Long Beach, where the patients are sicker and whole columns were never recorded. Training on Cleveland and scoring on the other three hospitals turns a well-worn benchmark into the question that matters: does the model travel?

**Task.** Train on the 303 Cleveland Clinic patients, predict narrowed coronary arteries for 617 patients of three other hospitals.

**Kind.** Transfer: train on one source, score on another.

**Data.** [Heart Disease (UCI)](https://archive.ics.uci.edu/dataset/45/heart+disease), UCI Machine Learning Repository, CC BY 4.0. Please cite: Janosi, Steinbrunn, Pfisterer and Detrano, Heart Disease, UCI Machine Learning Repository, 1989 (Hungarian Institute of Cardiology, University Hospitals Zurich and Basel, V.A. Medical Center Long Beach, Cleveland Clinic Foundation).

`python problems/heart-disease-transfer/prepare.py data/heart-disease-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Train: Cleveland Clinic. Test: the three other hospitals (Hungarian Institute of Cardiology in
Budapest, two university hospitals in Zurich and Basel, and the Long Beach V.A.). X_*.npy: float32,
patients x 13 columns (age, sex, chest pain, blood pressure, cholesterol, ECG, exercise test...),
NaN when not recorded. features.txt names them. y_*.npy: 1 if a coronary artery is narrowed by more
than half on angiography, 0 if not. Blood pressure and cholesterol written as 0 are read as missing:
the Swiss hospital recorded no cholesterol at all. ids_*.txt: hospital and row number.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, features):
    # X_train: Cleveland, X_test: Budapest, Zurich and Basel, Long Beach
    # X_*: patients x 13 columns, NaN when the hospital did not record it
    # y_train: 1 a coronary artery is narrowed by more than half, 0 not
    return scores  # one per patient, higher = more likely narrowed
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py heart-disease-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Look at what breaks rather than at the score alone: the Swiss hospital recorded no cholesterol at all and almost no fasting sugar, and 60% of the test patients have narrowed arteries against 46% in Cleveland.
