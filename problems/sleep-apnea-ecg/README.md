# Spot sleep apnea minute by minute from a single ECG lead

Sleep apnea, breathing that stops again and again during sleep, is common and mostly undiagnosed. The reference test is a night in a sleep lab with many sensors. Each pause also leaves a trace on the heart: the rate swings slow-fast in cycles, and breathing changes the height of the beats. If one ECG lead is enough to find the apnea minutes, a patch or a watch could screen at home. The split is the one of the 2000 PhysioNet challenge.

**Task.** Train on the nights of 35 people, tell for each minute of 35 other people's nights whether their breathing stopped.

**Kind.** Beat: beat the best score on the board.

**Data.** [Apnea-ECG Database](https://physionet.org/content/apnea-ecg/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/apnea-ecg-database-70-overnight-single-lead-ecgs-from-marburg-with-a-minute). Please cite: Penzel et al., The Apnea-ECG Database, Computers in Cardiology 2000; Goldberger et al., PhysioNet, 2000.

`python problems/sleep-apnea-ecg/prepare.py data/sleep-apnea-ecg` downloads the data from its official source and
builds the arrays the scorer uses:

Download the Apnea-ECG Database (PhysioNet) and build the arrays, one row per minute of a night.

X_*.npy: float32, minutes x 6000 samples (one ECG lead, 100 Hz, millivolts). y_*.npy: 1 if an expert
marked apnea or hypopnea during that minute (from the full sleep study, with breathing sensors), 0 if
not. groups_*.npy: the night (one person), rows in time order within each night. features.txt.
Split as in the PhysioNet/CinC Challenge 2000 (split.csv): the 35 recordings released for learning
(a01-a20, b01-b05, c01-c10) train, the 35 withheld ones (x01-x35) test. Each recording is a different
person.

**Metric.** AUROC over all test minutes on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info, groups_train, groups_test):
    # X_*: minutes x 6000 samples, one ECG lead, 100 Hz, millivolts
    # y_train: 1 apnea or hypopnea during the minute, 0 not
    # groups_*: the night of each minute, rows in time order
    return scores  # one per minute, higher = more likely apnea
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py sleep-apnea-ecg <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Apnea comes in runs of minutes. A model that reads the whole night as a sequence, not one minute with its neighbours, should gain.
