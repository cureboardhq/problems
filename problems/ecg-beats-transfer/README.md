# Classify heartbeats recorded in another country, on other machines

A beat classifier is trained once and then used on recordings from other hospitals, other machines and other patients. This problem trains on the MIT-BIH recordings from Boston (1970s) and tests on the INCART recordings from St Petersburg: another lead, another sampling rate, patients tested for coronary artery disease. Ventricular beats are far more common in the test set. The rare classes decide the score.

**Task.** Train on the heartbeats of 44 Holter recordings from Boston, label every beat of 75 recordings from St Petersburg: normal, supraventricular, ventricular or fusion.

**Kind.** Transfer: train on one source, score on another.

**Data.** [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and [St Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/), both Open Data Commons Attribution 1.0. [Cureboard page (MIT-BIH)](https://cureboard.org/datasets/mit-bih-arrhythmia-database-48-half-hour-two-lead-holter-ecgs-from-47-boston), [Cureboard page (INCART)](https://cureboard.org/datasets/st-petersburg-incart-75-half-hour-12-lead-holter-recordings-from-32-patients). Please cite: Moody and Mark, The impact of the MIT-BIH Arrhythmia Database, IEEE Engineering in Medicine and Biology 2001; Goldberger et al., PhysioNet, 2000.

`python problems/ecg-beats-transfer/prepare.py data/ecg-beats-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download two PhysioNet arrhythmia databases and build the arrays, one row per heartbeat: train on
MIT-BIH (Boston), test on INCART (St Petersburg).

Train: the MIT-BIH Arrhythmia Database, the 44 recordings without a pacemaker (lead MLII, 360 Hz).
Test: the St Petersburg INCART 12-lead Arrhythmia Database, 75 half-hour recordings from 32 patients
(lead II, recorded at 257 Hz and resampled to 360 Hz). X_*.npy: float32, beats x 721. Column 0 is the
time of the beat's R peak in seconds from the start of its recording; columns 1 to 720 are the lead
from 1 s before to 1 s after that peak (millivolts). y_*.npy: the beat class of the AAMI standard:
0 N (normal and bundle branch block beats), 1 S (supraventricular ectopic), 2 V (ventricular
ectopic), 3 F (fusion). Unclassifiable beats (Q) and beats closer than 1 s to either end of a
recording are left out. groups_*.npy: the recording, rows in time order within each recording.
ids_*.txt: the recordings, with the patient for INCART (several recordings can come from one patient).

**Metric.** Macro F1 over the 4 beat classes on the test set, higher is better. Accuracy and Cohen's kappa are shown too.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, features, groups_train, groups_test):
    # X_*: beats x 721: R peak time in s, then the ECG from -1 s to +1 s (360 Hz, mV)
    # (train: MIT-BIH lead MLII, test: INCART lead II)
    # y_train: 0 N, 1 S (supraventricular), 2 V (ventricular), 3 F (fusion)
    # groups_*: the recording of each beat, rows in time order
    return scores  # beats x 4, the highest is the predicted class
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py ecg-beats-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Score the same model on ecg-beats too: a method that holds on new people and on a new hospital is worth more than one that wins only one board.
