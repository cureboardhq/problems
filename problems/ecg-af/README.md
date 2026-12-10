# Spot atrial fibrillation on a 30-second handheld ECG

Atrial fibrillation is the most common heart rhythm problem and a major cause of stroke, often without symptoms. These recordings come from a handheld device people hold with two fingers, the kind of check a watch can now do. The hard part is the rest: other abnormal rhythms and noisy recordings that look like AF.

**Task.** Train on 6,800 single-lead recordings, sort 1,700 others into normal, AF, other rhythm or noise.

**Kind.** Beat: beat the best score on the board.

**Data.** [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/physionet-computing-in-cardiology-challenge-2017-atrial-fibrillation). Please cite: Clifford et al., AF classification from a short single lead ECG recording: the PhysioNet/Computing in Cardiology Challenge 2017.

`python problems/ecg-af/prepare.py data/ecg-af` downloads the data from its official source and
builds the arrays the scorer uses:

Download the PhysioNet/CinC Challenge 2017 training set (single-lead ECGs from a handheld device)
and build the fixed train/test arrays.

Writes X_train.npy / X_test.npy (float32, recordings x 18,000 samples: 60 s at 300 Hz, millivolts,
NaN after the end of a shorter recording; the few longer ones are cut at 60 s), y_train.npy /
y_test.npy (class index: 0 Normal, 1 AF, 2 Other rhythm, 3 Noisy), features.txt and ids_*.txt.
Labels are the challenge's revised reference (REFERENCE-v3). The split comes from split.csv:
20% of each class, drawn once, never changes.

**Metric.** Mean F1 of Normal, AF and Other (challenge score) on the test set, higher is better. Accuracy, macro F1 and Cohen's kappa are shown too.

**Published score.** 0.83: best teams of the 2017 challenge, on its hidden test set.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of classes), one score per class; the highest is the prediction.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: recordings x 18,000 samples, one lead, 300 Hz, millivolts, NaN after the end
    # y_train: 0 normal, 1 AF, 2 other rhythm, 3 too noisy
    return scores  # recordings x 4, the highest is the predicted class
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py ecg-af <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The baseline only measures how regular the beats are. The shape of each beat is left untouched.
