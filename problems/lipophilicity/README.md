# Predict how much a molecule prefers fat to water

How much a molecule prefers oil to water decides how it crosses membranes, how long it stays in the body and how much of it sticks to blood proteins. Medicinal chemists measure logD on almost every series because it predicts so much of the rest. A model that gets it right from the structure saves a measurement on every new idea, and the test set holds ring systems it has never seen.

**Task.** Train on 3,360 drug-like molecules with a measured logD at pH 7.4, predict it for 840 molecules with new ring systems.

**Kind.** Beat: beat the best score on the board.

**Data.** [Lipophilicity, ChEMBL (MoleculeNet)](https://moleculenet.org/datasets-1), curated from ChEMBL (CC BY-SA 3.0), MoleculeNet copy distributed with DeepChem (MIT licence). Please cite: Gaulton et al., The ChEMBL database, Nucleic Acids Research 2017; Wu et al., MoleculeNet, Chemical Science 2018.

`python problems/lipophilicity/prepare.py data/lipophilicity` downloads the data from its official source and
builds the arrays the scorer uses:

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: float32, the measured logD at pH 7.4 (how much the molecule prefers octanol over water).
Molecules RDKit cannot read are left out. Split by scaffold (split.csv, frozen): molecules sharing a
ring system stay on the same side, so the test set holds chemistry the model has not seen.

**Metric.** Root mean squared error of the prediction on the test set, lower is better. The mean absolute error and the correlation are shown too.

**What to write.** `solution.py` with one function. It returns one predicted value per row of `X_test`.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: the measured logD at pH 7.4
    return values  # one predicted logD per molecule
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py lipophilicity <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** RDKit computes a rough logP in a millisecond: use it as a feature and see how much the model adds on top of it.
