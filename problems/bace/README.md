# Predict which molecules block the enzyme behind amyloid plaques

BACE-1 is the enzyme that makes the first cut in the protein whose fragments pile up as amyloid plaques in Alzheimer's disease, and twenty years of medicinal chemistry went into blocking it. The published set holds 1,513 molecules with their measured activity on the human enzyme, one of the better documented single-target series in the open. Here only the structure is given, so the question is whether a model can tell an inhibitor from a near miss in chemistry it has not seen.

**Task.** Train on 1,210 tested molecules, predict which of 303 others, with new ring systems, inhibit BACE-1.

**Kind.** Beat: beat the best score on the board.

**Data.** [BACE-1 (MoleculeNet)](https://moleculenet.org/datasets-1), the BACE-1 set, MoleculeNet copy distributed with DeepChem (MIT licence). Please cite: Subramanian et al., Computational modeling of beta-secretase 1 (BACE-1) inhibitors using ligand based approaches, Journal of Chemical Information and Modeling 2016; Wu et al., MoleculeNet, Chemical Science 2018.

`python problems/bace/prepare.py data/bace` downloads the data from its official source and
builds the arrays the scorer uses:

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: 1 the molecule inhibits BACE-1 (IC50 under 100 nanomolar, the label published with the set),
0 it does not. Only the structure is kept: the descriptor columns of the file are left out, so everyone
starts from the molecule. Molecules RDKit cannot read are left out. Split by scaffold (split.csv,
frozen): molecules sharing a ring system stay on the same side.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: 1 the molecule inhibits BACE-1, 0 it does not
    return scores  # one per molecule, higher = more likely an inhibitor
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py bace <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The descriptor columns of the published file are left out on purpose. Computing your own from the molecule is allowed and is probably the first thing to try.
