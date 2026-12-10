# Score sleep stages from brain waves, 30 seconds at a time

A sleep lab records a whole night of brain waves, then a technician scores it by hand, 30 seconds at a time, about 1,000 screens per night. Automatic scoring would make sleep studies cheaper and home tests possible. N1, the light doze between wake and sleep, is where models and humans disagree most.

**Task.** Train on the nights of 16 people, score every 30 seconds of 4 other people's nights: wake, N1, N2, N3 or REM.

**Kind.** Beat: beat the best score on the board.

**Data.** [Sleep-EDF Expanded (Sleep Cassette)](https://physionet.org/content/sleep-edfx/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/sleep-edf-expanded-197-whole-night-recordings-with-hand-scored-hypnograms). Please cite: Kemp et al., Analysis of a sleep-dependent neuronal feedback loop, IEEE TBME 2000; Goldberger et al., PhysioNet, 2000.

`python problems/sleep-stages/prepare.py data/sleep-stages` downloads the data from its official source and
builds the arrays the scorer uses:

Download Sleep-EDF (the 20 first subjects of the Sleep Cassette study, PhysioNet) and build the arrays.

One row per 30-second epoch of a night: X_*.npy (float32, epochs x 3000 samples x 3 channels at
100 Hz: EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG, microvolts), y_*.npy (stage: 0 Wake, 1 N1, 2 N2, 3 N3,
4 REM; stages 3 and 4 of the old scoring are merged into N3), groups_*.npy (the night: subject x 10 +
night), features.txt. Rows are in time order within each night. As in most papers, each night keeps
30 minutes of wake before the first and after the last sleep epoch; movement and unscored epochs are
left out. Split by person (split.csv): 16 subjects train, 4 test, never mixed.

**Metric.** Macro F1 over the 5 stages on the test set, higher is better. Accuracy and Cohen's kappa are shown too.

**Published score.** 0.77: DeepSleepNet (Supratak et al., 2017), macro F1 by cross-validation on the same 20 people.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    # X_*: epochs x 3000 samples x 3 channels (EEG Fpz-Cz, EEG Pz-Oz, EOG), 100 Hz, microvolts
    # y_train: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM; groups_*: the night of each epoch, rows in time order
    return scores  # epochs x 5, the highest is the predicted stage
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py sleep-stages <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Stages follow each other in patterns through the night. A model that reads the sequence, not single epochs, should gain.
