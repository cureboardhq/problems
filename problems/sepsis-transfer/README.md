# Warn of sepsis early, in a hospital the model has never seen

Sepsis kills fast and every hour of delay counts, so hospitals want alarms that fire early. Many alarms that look good where they were built fail in the next hospital: other patients, other habits, other machines. This problem trains on one hospital system and tests on another, which is what a real deployment looks like.

**Task.** Train on one hospital system's ICU stays, predict from the first 24 hours who develops sepsis later, in another.

**Kind.** Transfer: train on one source, score on another.

**Data.** [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), CC BY 4.0. Please cite: Reyna et al., Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019, Critical Care Medicine 2020.

`python problems/sepsis-transfer/prepare.py data/sepsis-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download the PhysioNet/CinC Challenge 2019 ICU data (two hospital systems) and build the arrays.

Train: hospital system A. Test: hospital system B. For every stay of at least 24 hours with no sepsis
label during those 24 hours, X holds the first 24 hours (float32, stays x 24 hours x 39 variables,
hourly values as published, NaN when not measured) and y says whether the sepsis label appears later
in the stay (1) or never (0). The challenge's label turns on 6 hours before clinical sepsis onset.
Writes X_*.npy, y_*.npy, features.txt and ids_*.txt (patient file names). Downloads about 40,000
small files from PhysioNet's open copy on AWS.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, variables):
    # X_train: hospital A, X_test: hospital B
    # X_*: stays x 24 hours x 39 variables (vital signs, labs, age, sex...), NaN when not measured
    # y_train: 1 the sepsis label appears after the first 24 hours, 0 never
    return scores  # one per stay, higher = higher risk
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py sepsis-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Score your model on hospital A with cross-validation too: the gap with hospital B is the cost of moving.
