# Find the molecules that stop HIV replicating

The US National Cancer Institute screened tens of thousands of compounds for their ability to stop HIV replicating in cells, and published the result for every one of them, hits and misses alike. Screens like this are the raw material of antiviral discovery, and fewer than four compounds in a hundred do anything at all. A model that ranks a library before the plates are run keeps the bench work for the molecules worth testing.

**Task.** Train on 32,896 screened compounds, rank 8,224 molecules with new ring systems by how likely they are to stop HIV replicating.

**Kind.** Beat: beat the best score on the board.

**Data.** [NCI AIDS antiviral screen (MoleculeNet)](https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/158204006/AIDS+Antiviral+Screen+Data), public data of the US National Cancer Institute, MoleculeNet copy distributed with DeepChem (MIT licence). Please cite: AIDS Antiviral Screen, Developmental Therapeutics Program, US National Cancer Institute; Wu et al., MoleculeNet, Chemical Science 2018.

`python problems/hiv-activity/prepare.py data/hiv-activity` downloads the data from its official source and
builds the arrays the scorer uses:

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: 1 the molecule stopped HIV replicating in the screen (confirmed active), 0 it did not.
Molecules RDKit cannot read are left out. Split by scaffold (split.csv, frozen): molecules sharing a
ring system stay on the same side, so the test set holds chemistry the model has not seen.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: 1 the compound was confirmed active against HIV, 0 it was not
    return scores  # one per molecule, higher = more likely active
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py hiv-activity <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** 217 actives among 8,224 test molecules: watch AUPRC next to AUROC, it says whether the top of your list is worth screening.
