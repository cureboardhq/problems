# Recognise Parkinson's disease from the way people walk, in a study the model has never seen

Parkinson's disease changes the way people walk: shorter steps, and a rhythm that varies more from one stride to the next. Insoles or shoe sensors could follow the disease at home, between visits. The data come from three studies of the same lab in Tel Aviv. Each study recruited its own patients and controls, so a model can learn the study instead of the disease; testing on a study kept out shows what is left. With 64 test people, one person moves the score by about 0.02, so small gains mean little.

**Task.** Train on two minutes of walking of people from two studies, tell who has Parkinson's disease in a third study.

**Kind.** Transfer: train on one source, score on another.

**Data.** [Gait in Parkinson's Disease](https://physionet.org/content/gaitpdb/1.0.0/), Open Data Commons Attribution 1.0. [Cureboard page](https://cureboard.org/datasets/gait-in-parkinson-s-disease-foot-pressure-walking-records-from-93-patients). Please cite: Frenkel-Toledo et al., Effect of gait speed on gait rhythmicity in Parkinson's disease, Journal of NeuroEngineering and Rehabilitation 2005 (study Si); Hausdorff et al., European Journal of Neuroscience 2007 (study Ju); Yogev et al., European Journal of Neuroscience 2005 (study Ga); Goldberger et al., PhysioNet, 2000.

`python problems/parkinson-gait-transfer/prepare.py data/parkinson-gait-transfer` downloads the data from its official source and
builds the arrays the scorer uses:

Download Gait in Parkinson's Disease (PhysioNet) and build the arrays, one row per person.

Each person walked at their usual pace for about 2 minutes on level ground, with 8 force sensors under
each foot. The data come from three studies of the same lab (Ga, Ju and Si). Train: studies Ga and Ju.
Test: study Si. One walk per person (the first, under usual conditions). X_*.npy: float32, people x
10,000 samples (100 s at 100 Hz) x 18 signals (8 sensors under the left foot, 8 under the right foot,
total force of the left foot, total of the right foot; Newtons; NaN after the end of a shorter walk).
y_*.npy: 1 Parkinson's disease, 0 healthy control of similar age. ids_*.txt, features.txt.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, signals):
    # X_*: people x 10,000 samples (100 s at 100 Hz) x 18 force signals (8 left, 8 right, 2 totals), Newtons
    # y_train: 1 Parkinson's disease, 0 healthy control (X_train: studies Ga and Ju, X_test: study Si)
    return scores  # one per person, higher = more likely Parkinson's
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py parkinson-gait-transfer <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Stride-to-stride variability is the known marker. Measure it carefully (clean heel strikes, outlier strides removed) before adding anything else.
