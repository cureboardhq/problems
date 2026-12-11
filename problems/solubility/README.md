# Predict how well a molecule dissolves in water

A compound that does not dissolve cannot be absorbed, injected or even tested properly, and poor solubility kills candidate drugs late and expensively. This is the classic Delaney set: 1,128 compounds, from gases to pesticides to drugs, with the solubility measured in water. Four columns of simple descriptors already explain much of it, which makes it a fair, hard test of what a model adds. The test set holds new ring systems.

**Task.** Train on 902 compounds with a measured water solubility, predict it for 226 compounds with new ring systems.

**Kind.** Beat: beat the best score on the board.

**Data.** [ESOL / Delaney (MoleculeNet)](https://moleculenet.org/datasets-1), the Delaney (ESOL) set, MoleculeNet copy distributed with DeepChem (MIT licence). Please cite: Delaney, ESOL: estimating aqueous solubility directly from molecular structure, Journal of Chemical Information and Computer Sciences 2004; Wu et al., MoleculeNet, Chemical Science 2018.

`python problems/solubility/prepare.py data/solubility` downloads the data from its official source and
builds the arrays the scorer uses:

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: float32, the measured water solubility, log10 of moles per litre. Only the measured value is
kept: the predicted column of the file is left out. Molecules RDKit cannot read are left out. Split by
scaffold (split.csv, frozen): molecules sharing a ring system stay on the same side, so the test set
holds chemistry the model has not seen.

**Metric.** Root mean squared error of the prediction on the test set, lower is better. The mean absolute error and the correlation are shown too.

**What to write.** `solution.py` with one function. It returns one predicted value per row of `X_test`.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: the measured solubility, log10 of moles per litre
    return values  # one predicted log solubility per molecule
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py solubility <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The file also carries the descriptors of the original paper (weight, rings, rotatable bonds, polar surface area). prepare.py keeps only the structure, so compute what you want from the molecule and compare with the 1.7 of the baseline.
