# Read from the EEG which hand a person imagines moving

A brain-computer interface lets a person who cannot move, after a stroke or with ALS, drive a cursor or a wheelchair by imagining a movement. Imagining the right hand quiets a rhythm over the left side of the brain, and the reverse. The catch is that each brain is different, so systems are calibrated for each user, a tiring session. A model that works on a new person from the first minute would remove that step. Here no test person is seen in training.

**Task.** Train on the EEG of about 84 people, tell for 21 others whether they imagine moving their left or their right fist.

**Kind.** Beat: beat the best score on the board.

**Data.** [EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/), Open Data Commons Attribution 1.0. Please cite: Schalk et al., BCI2000: a general-purpose brain-computer interface (BCI) system, IEEE TBME 2004; Goldberger et al., PhysioNet, 2000.

`python problems/motor-imagery/prepare.py data/motor-imagery` downloads the data from its official source and
builds the arrays the scorer uses:

Download the EEG Motor Movement/Imagery Dataset (PhysioNet) and build the arrays, one row per trial.

Uses runs 4, 8 and 12 of each person: a target appears on the left or the right of a screen and the
person imagines opening and closing that fist, without moving, for about 4 seconds. X_*.npy: float32,
trials x 640 samples x 64 channels (the first 4 s after the cue, 160 Hz, microvolts). y_*.npy: 1 right
fist, 0 left fist. groups_*.npy: the person. features.txt: the channel names (10-10 system).
The few people recorded at another sampling rate are left out. Split by person (split.csv, drawn
once): 20% of the people test, never mixed.

**Metric.** AUROC (right versus left fist) on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    # X_*: trials x 640 samples x 64 channels, 160 Hz, microvolts (4 s after the cue)
    # y_train: 1 imagined right fist, 0 imagined left fist
    # groups_*: the person of each trial
    return scores  # one per trial, higher = more likely right
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py motor-imagery <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Each test person comes with all their trials, unlabelled. Aligning each person's EEG before classifying (Euclidean or Riemannian alignment of covariance matrices) is the known trick for new users.
