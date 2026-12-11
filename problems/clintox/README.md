# Tell which drug candidates fail a trial for toxicity

Most drug candidates that reach people never become medicines, and being toxic is one of the reasons a trial is stopped. This set pairs molecules that went through to approval with molecules whose trials were halted for toxicity. Reading that risk from the structure, before anyone takes the compound, is one of the oldest hopes of the field. The test set holds new families of molecules, and only one molecule in fourteen failed, so the ranking at the top of the list is what matters.

**Task.** Train on 1,184 molecules with a known fate, predict which of 296 others, with new ring systems, failed a clinical trial for toxicity.

**Kind.** Beat: beat the best score on the board.

**Data.** [ClinTox (MoleculeNet)](https://moleculenet.org/datasets-1), the MoleculeNet copy distributed with DeepChem (MIT licence); the labels come from the published ClinTox set. Please cite: Gayvert, Madhukar and Elemento, A data-driven approach to predicting successes and failures of clinical trials, Cell Chemical Biology 2016; Wu et al., MoleculeNet, Chemical Science 2018.

`python problems/clintox/prepare.py data/clintox` downloads the data from its official source and
builds the arrays the scorer uses:

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: 1 the compound failed a clinical trial because of toxicity, 0 it did not. Molecules RDKit
cannot read are left out. Split by scaffold (split.csv, frozen): molecules sharing a ring system stay
on the same side, so the test set holds chemistry the model has not seen.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: one SMILES string per molecule (read it with RDKit, installed)
    # y_train: 1 the trial was halted for toxicity, 0 it was not
    return scores  # one per molecule, higher = more likely toxic
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py clintox <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Only 21 of the test molecules are toxic: a small change in the ranking moves the score a lot. Cross-validate by scaffold on the training set, not at random, or you will fool yourself.
