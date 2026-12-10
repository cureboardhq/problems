# Read five heart conditions from a 12-lead ECG

PTB-XL is the reference set of hospital ECGs: 10 seconds, 12 leads, read by cardiologists. Each ECG carries one or more of five classes: normal, heart attack (MI), ST/T changes, conduction problems and enlarged heart. The authors' benchmark reached 0.925; the first goal is to reach it again with open code, the next to pass it.

**Task.** Train on 19,230 ECGs, tell which diagnostic classes cardiologists wrote for 2,158 others.

**Kind.** Reproduce: reach the published score with open code, then pass it.

**Data.** [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/ptb-xl-21-799-clinical-12-lead-ecgs-from-18-869-patients-labelled). Please cite: Wagner et al., PTB-XL, a large publicly available electrocardiography dataset, Scientific Data 2020.

`python problems/ecg-diagnosis/prepare.py data/ecg-diagnosis` downloads the data from its official source and
builds the arrays the scorer uses:

Download PTB-XL (PhysioNet, 100 Hz version) and build the fixed train/test arrays.

Writes X_train.npy / X_test.npy (float32, ECGs x 1000 samples x 12 leads, millivolts, 10 s at 100 Hz),
y_train.npy / y_test.npy (float32, ECGs x 5: NORM, MI, STTC, CD, HYP, 1 when the cardiologists'
report holds a statement of that class), features.txt (the 12 lead names) and ids_*.txt (ecg_id).
The split is the one recommended by the PTB-XL authors: folds 1 to 9 train, fold 10 test. ECGs
without any diagnostic statement are left out, as in the published benchmark.

**Metric.** Mean AUROC over the 5 classes on the test set, higher is better. Mean AUPRC is shown too.

**Published score.** 0.925: Strodthoff et al., IEEE JBHI 2021, xresnet1d101, same split.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of labels), one score per label.

```python
def predict(X_train, y_train, X_test, leads):
    # X_*: ECGs x 1000 samples x 12 leads, millivolts, 10 s at 100 Hz
    # y_train: ECGs x 5 (NORM, MI, STTC, CD, HYP), 1 when present
    return scores  # ECGs x 5, higher = more likely
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py ecg-diagnosis <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The baseline uses no neural network. A small 1D convolutional network is the natural next step.
