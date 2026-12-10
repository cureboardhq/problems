# Read a person's age from their heart's electrical trace

An ECG changes with age, and models can read age from it. When the ECG looks older than the person, studies link the gap to heart disease and earlier death, the same idea as blood age clocks. The better the guess on ordinary people, the more the gap means.

**Task.** Train on 19,342 ECGs, guess the age of 2,164 other people from 10 seconds of their heartbeat.

**Kind.** Beat: beat the best score on the board.

**Data.** [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/ptb-xl-21-799-clinical-12-lead-ecgs-from-18-869-patients-labelled). Please cite: Wagner et al., PTB-XL, a large publicly available electrocardiography dataset, Scientific Data 2020.

`python problems/ecg-age/prepare.py data/ecg-age` downloads the data from its official source and
builds the arrays the scorer uses:

Download PTB-XL (PhysioNet, 100 Hz version) and build the fixed train/test arrays for age.

Writes X_train.npy / X_test.npy (float32, ECGs x 1000 samples x 12 leads, millivolts, 10 s at 100 Hz),
y_train.npy / y_test.npy (age in years), features.txt (the 12 lead names) and ids_*.txt (ecg_id).
Split: folds 1 to 9 train, fold 10 test, as recommended by the PTB-XL authors (one person never
sits on both sides). ECGs without an age, or from people over 89 (their age is hidden), are left out.

**Metric.** Mean absolute error (years) on the test set, lower is better. RMSE and Pearson r are shown too.

**What to write.** `solution.py` with one function. It returns one number per row of `X_test`.

```python
def predict(X_train, y_train, X_test, leads):
    # X_*: ECGs x 1000 samples x 12 leads, millivolts, 10 s at 100 Hz
    # y_train: age in years (people over 89 are left out: their age is hidden)
    return predicted_ages  # one per row of X_test
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py ecg-age <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Compare with the blood clocks: do the heart and the blood age at the same pace?
