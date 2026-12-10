# Predict which chemicals are toxic, on chemistry the model has never seen

US agencies ran thousands of chemicals, drugs, pesticides and food additives through 12 lab tests that flag hormone disruption and cell stress; this set holds about 7,800 of them. Testing every new compound is slow and costly, so a model that flags toxic ones from their structure saves time and animals. The test set holds new families of molecules, as in real life.

**Task.** Train on 6,258 molecules, predict 12 toxicity tests for 1,565 molecules with new ring systems.

**Kind.** Beat: beat the best score on the board.

**Data.** [Tox21 (MoleculeNet copy)](https://tripod.nih.gov/tox21/challenge/), public data of the US Tox21 programme; copy from MoleculeNet. Please cite: Wu et al., MoleculeNet: a benchmark for molecular machine learning, Chemical Science 2018.

`python problems/tox21/prepare.py data/tox21` downloads the data from its official source and
builds the arrays the scorer uses:

Download Tox21 (12 toxicity tests on about 7,800 chemicals, MoleculeNet copy) and build the arrays.

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: float32, molecules x 12 tests, 1 active, 0 inactive, NaN not tested.
features.txt: the 12 test names. Split by scaffold (split.csv, frozen): molecules sharing a ring
system stay on the same side, so the test set holds chemistry the model has not seen.

**Metric.** Mean AUROC over the 12 tests on the test set, higher is better. Mean AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns an array of shape (rows of `X_test`, number of labels), one score per label.

```python
def predict(X_train, y_train, X_test, tests):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: molecules x 12 tests, 1 active, 0 inactive, NaN not tested
    return scores  # molecules x 12, higher = more likely active
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py tox21 <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Twelve tests on the same molecules: a model that learns them together may beat twelve separate ones.
