# Classify the heartbeats of people the model has never seen

Holter monitors record a day or more of heartbeats, often 100,000 of them, and software has to sort them: most are normal, a few are early beats from the upper or lower chambers of the heart. Models trained and tested on beats of the same people look nearly perfect; on new people they fall apart, because every heart has its own beat shape. This problem tests on new people only, as in the standard inter-patient split of de Chazal and colleagues. The rare classes (supraventricular and fusion beats) decide the score.

**Task.** Train on the heartbeats of 22 people, label every beat of 22 other people: normal, supraventricular, ventricular or fusion.

**Kind.** Beat: beat the best score on the board.

**Data.** [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/mit-bih-arrhythmia-database-48-half-hour-two-lead-holter-ecgs-from-47-boston). Please cite: Moody and Mark, The impact of the MIT-BIH Arrhythmia Database, IEEE Engineering in Medicine and Biology 2001; de Chazal, O'Dwyer and Reilly, Automatic classification of heartbeats using ECG morphology and heartbeat interval features, IEEE TBME 2004 (the split); Goldberger et al., PhysioNet, 2000. Note: recordings 201 and 202 come from the same man and the standard split puts one on each side; we keep the split as published so scores compare with the literature.

`python problems/ecg-beats/prepare.py data/ecg-beats` downloads the data from its official source and
builds the arrays the scorer uses:

Download the MIT-BIH Arrhythmia Database (PhysioNet) and build the arrays, one row per heartbeat.

X_*.npy: float32, beats x 721. Column 0 is the time of the beat's R peak in seconds from the start of
its recording; columns 1 to 720 are lead MLII from 1 s before to 1 s after that peak (360 Hz,
millivolts). y_*.npy: the beat class of the AAMI standard: 0 N (normal and bundle branch block beats),
1 S (supraventricular ectopic), 2 V (ventricular ectopic), 3 F (fusion). groups_*.npy: the recording
(one person), rows in time order within each recording. features.txt: the column names.
Split (split.csv) as in de Chazal et al. 2004, by person: 22 recordings train (DS1), 22 others test
(DS2); the 4 recordings with a pacemaker are left out, as are unclassifiable beats (Q) and beats
closer than 1 s to either end of a recording.

**Metric.** Macro F1 over the 4 beat classes on the test set, higher is better. Accuracy and Cohen's kappa are shown too.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, features, groups_train, groups_test):
    # X_*: beats x 721: R peak time in s, then lead MLII from -1 s to +1 s (360 Hz, mV)
    # y_train: 0 N, 1 S (supraventricular), 2 V (ventricular), 3 F (fusion)
    # groups_*: the person of each beat, rows in time order
    return scores  # beats x 4, the highest is the predicted class
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py ecg-beats <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Timing relative to each person's own rhythm is what carries over to new people. Beat shape compared with the person's typical beat, not with other people's, is the next lever.
