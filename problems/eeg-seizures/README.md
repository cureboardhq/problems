# Detect epileptic seizures in the EEG of children the model has never seen

Children with epilepsy that drugs do not control are monitored for days with scalp electrodes, and someone has to find the seizures in the recording. Detectors that work on a person they were tuned on are common; a detector that works on a new child, with no example of their seizures, is the harder and more useful one. Every test child here is unseen in training. Seizure windows are rare, so watch the AUPRC as well as the AUROC.

**Task.** Train on scalp EEG of some children with epilepsy, tell for each 10 seconds of other children's EEG whether a seizure is going on.

**Kind.** Beat: beat the best score on the board.

**Data.** [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/chb-mit-scalp-eeg-database-days-of-continuous-eeg-from-22-children-with-drug). Please cite: Shoeb, Application of machine learning to epileptic seizure onset detection and treatment, PhD thesis, MIT 2009; Goldberger et al., PhysioNet, 2000.

`python problems/eeg-seizures/prepare.py data/eeg-seizures` downloads the data from its official source and
builds the arrays the scorer uses:

Download the CHB-MIT Scalp EEG Database (PhysioNet) and build the arrays, one row per 10 seconds of EEG.

Only the files (mostly one hour long) that contain a seizure are used: 141 files from the 24 cases
chb01 to chb24, of which 3 (chb12_27 to chb12_29, another montage) are left out. chb21 is chb01
recorded again 1.5 years later, so both count as one person: 23 people. From each file:
every 10-second window fully inside a seizure (y = 1) and 60 windows drawn at random among those fully
outside (y = 0); windows that straddle a seizure edge are left out. X_*.npy: float32, windows x 1280
samples x 18 channels (the standard bipolar montage, resampled from 256 to 128 Hz, microvolts).
groups_*.npy: the person. features.txt: the channel names. Rows are in time order within each file.
Split by person (split.csv, drawn once): about a quarter of the people test, never mixed.

**Metric.** AUROC over all test windows on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, channels, groups_train, groups_test):
    # X_*: windows x 1280 samples x 18 channels (bipolar montage), 128 Hz, microvolts, 10 s each
    # y_train: 1 the window is inside a seizure, 0 outside
    # groups_*: the person of each window
    return scores  # one per window, higher = more likely seizure
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py eeg-seizures <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Seizures differ from child to child, but each child's background EEG is known without labels: compare each window with the same child's usual EEG.
