# Predict who dies in hospital from the first 48 hours in intensive care

Intensive care units score how sick a patient is to plan care and compare hospitals. The classic scores use a handful of values from the first day. Here you get the whole first 48 hours, hour by hour: vital signs, lab tests, fluids. About one patient in seven died in hospital.

**Task.** Train on 8,000 ICU stays, rank 4,000 others by their risk of dying before leaving hospital.

**Kind.** Beat: beat the best score on the board.

**Data.** [PhysioNet/CinC Challenge 2012 (MIMIC-II)](https://physionet.org/content/challenge-2012/1.0.0/), Open Data Commons Attribution 1.0. Please cite: Silva et al., Predicting in-hospital mortality of ICU patients: the PhysioNet/Computing in Cardiology Challenge 2012.

`python problems/icu-mortality/prepare.py data/icu-mortality` downloads the data from its official source and
builds the arrays the scorer uses:

Download the PhysioNet/CinC Challenge 2012 ICU stays and build the fixed train/test arrays.

Each stay is the first 48 hours in intensive care of an adult, from MIMIC-II. Writes X_train.npy /
X_test.npy (float32, stays x 48 hours x 42 variables: the last value measured in each hour, NaN when
nothing was measured; urine is summed over the hour; the first 5 variables are fixed at admission and
repeated every hour), y_train.npy / y_test.npy (1 = died in hospital), features.txt (variable names)
and ids_*.txt (RecordID). Split as in the challenge: sets A and B train (8,000 stays), set C test
(4,000 stays).

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, variables):
    # X_*: stays x 48 hours x 42 variables (last value of each hour, NaN when not measured)
    # y_train: 1 died in hospital, 0 survived
    return scores  # one per stay, higher = higher risk
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py icu-mortality <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Missing values say something too: a test nobody ordered is information. Use it.
