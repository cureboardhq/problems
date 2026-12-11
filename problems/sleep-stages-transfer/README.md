# Score sleep stages in another study: poor sleepers, in hospital, some on a sleeping pill

Automatic sleep scoring is usually trained on healthy sleepers. The people who need a sleep study are not healthy sleepers: they wake up more, sleep lighter, and often take sleeping pills that change the brain waves. Sleep-EDF holds both: a study of healthy people sleeping at home, and a study in hospital of people with trouble falling asleep, given a placebo one night and temazepam the other. Train on the first, score the second. The training people are the same as in the sleep-stages problem, so the two scores show what the move costs.

**Task.** Train on 20 healthy people sleeping at home, score every 30 seconds of 44 nights of 22 people with trouble falling asleep, in hospital.

**Kind.** Transfer: train on one source, score on another.

**Data.** [Sleep-EDF Expanded (Sleep Cassette and Sleep Telemetry)](https://physionet.org/content/sleep-edfx/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/sleep-edf-expanded-197-whole-night-recordings-with-hand-scored-hypnograms). Please cite: Kemp et al., Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG, IEEE TBME 2000; Goldberger et al., PhysioNet, 2000.

`python problems/sleep-stages-transfer/prepare.py data/sleep-stages-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download Sleep-EDF Expanded (PhysioNet) and build the arrays: train on the Sleep Cassette study,
test on the Sleep Telemetry study.

Train: the 20 first people of the Sleep Cassette study (healthy, 25 to 34 years old, recorded at
home). Test: the 22 people of the Sleep Telemetry study (people with mild difficulty falling
asleep, recorded in hospital, two nights each: one after a placebo pill, one after temazepam,
a sleeping pill). Same channels, same scoring rules. One row per 30-second epoch: X_*.npy (float32,
epochs x 3000 samples x 3 channels at 100 Hz: EEG Fpz-Cz, EEG Pz-Oz, horizontal EOG, microvolts),
y_*.npy (0 Wake, 1 N1, 2 N2, 3 N3, 4 REM; stages 3 and 4 of the old scoring are merged into N3),
groups_*.npy (the night: study x 10,000 + subject x 10 + night), features.txt. Rows are in time order
within each night. Each night keeps 30 minutes of wake before the first and after the last sleep
epoch; movement and unscored epochs are left out.

**Metric.** Macro F1 over the 5 stages on the test set, higher is better. Accuracy and Cohen's kappa are shown too.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    # X_*: epochs x 3000 samples x 3 channels (EEG Fpz-Cz, EEG Pz-Oz, EOG), 100 Hz, microvolts
    # y_train: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM (X_train: Sleep Cassette, X_test: Sleep Telemetry)
    # groups_*: the night of each epoch, rows in time order
    return scores  # epochs x 5, the highest is the predicted stage
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py sleep-stages-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Normalise each night before scoring (per-night z-scores of the features): it removes part of what differs between the two studies.
