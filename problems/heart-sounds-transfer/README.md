# Tell abnormal heart sounds, recorded by another team with another stethoscope

Listening to the heart with a stethoscope is the cheapest heart check there is, but hearing a murmur takes training many doctors lack. A digital stethoscope with a good model could flag who needs an ultrasound. The 2016 PhysioNet challenge gathered recordings from six databases, made by different teams with different stethoscopes and patients. Models learn the quirks of each database; this problem keeps one database out for the test to measure what survives the move. Here the test set holds far more abnormal hearts than the training sets.

**Task.** Train on heart sound recordings from five databases, tell normal from abnormal hearts in a sixth one, collected elsewhere.

**Kind.** Transfer: train on one source, score on another.

**Data.** [PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/), Open Data Commons Attribution 1.0. Please cite: Liu et al., An open access database for the evaluation of heart sound algorithms, Physiological Measurement 2016; Clifford et al., Classification of normal/abnormal heart sound recordings: the PhysioNet/Computing in Cardiology Challenge 2016; Goldberger et al., PhysioNet, 2000.

`python problems/heart-sounds-transfer/prepare.py data/heart-sounds-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download the PhysioNet/CinC Challenge 2016 heart sound recordings and build the arrays.

The challenge's training data come from six databases (sets a to f), collected by different teams
with different stethoscopes, in different places and patients. Train: sets b to f. Test: set a.
X_*.npy: float32, recordings x 60,000 samples (heart sound, 60 s resampled from 2,000 to 1,000 Hz,
scaled to [-1, 1], NaN after the end of a shorter recording; longer ones are cut at 60 s).
y_*.npy: 1 abnormal (the person has a confirmed heart condition, such as a valve defect), 0 normal,
as in the challenge's REFERENCE.csv. ids_*.txt: the recording names.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: recordings x 60,000 samples, heart sound at 1000 Hz, NaN after the end
    # y_train: 1 abnormal, 0 normal (X_train: sets b to f, X_test: set a)
    return scores  # one per recording, higher = more likely abnormal
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py heart-sounds-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Find the heart sounds (S1, S2) first, then measure what happens between them: murmurs live in systole and diastole. Score with leave-one-database-out on the training sets too.
