# Predict which drugs get into the brain

The brain is walled off from the blood, and most molecules cannot get through. A drug for the brain must cross; a drug for the rest of the body is often better if it does not. Knowing from the structure alone saves months of lab work. The test set holds new families of molecules.

**Task.** Train on 1,600 molecules, predict which of 400 others cross the blood-brain barrier.

**Kind.** Beat: beat the best score on the board.

**Data.** [BBBP (MoleculeNet)](https://moleculenet.org/datasets-1), copy from MoleculeNet. Please cite: Martins et al., A Bayesian approach to in silico blood-brain barrier penetration modeling, J Chem Inf Model 2012; Wu et al., MoleculeNet, 2018.

`python problems/bbbp/prepare.py data/bbbp` downloads the data from its official source and
builds the arrays the scorer uses:

Download BBBP (does a molecule cross the blood-brain barrier? MoleculeNet copy) and build the arrays.

X_*.npy: one SMILES string per molecule. y_*.npy: 1 crosses into the brain, 0 does not.
Molecules RDKit cannot read are left out. Split by scaffold (split.csv, frozen): molecules sharing
a ring system stay on the same side.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: 1 crosses into the brain, 0 does not
    return scores  # one per molecule, higher = more likely to cross
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py bbbp <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Size, charge and how much a molecule likes fat drive the crossing. Descriptors may beat fingerprints here.
