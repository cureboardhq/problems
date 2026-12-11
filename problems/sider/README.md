# Predict a drug's side effects from its structure

Every drug label lists the side effects seen with the drug, and a database collected them for 1,427 marketed medicines, grouped into organ systems: liver, eye, kidney, heart, skin and so on. Knowing which systems a molecule is likely to touch, from its structure alone, would let chemists steer away from trouble while a series is still cheap to change. The signal is weak and the labels are noisy (a side effect on a label is not proof the drug caused it), which is exactly why the baseline is beatable.

**Task.** Train on 1,141 marketed drugs, predict for 286 others, with new ring systems, which of 26 organ systems appear in their side effects.

**Kind.** Beat: beat the best score on the board.

**Data.** [SIDER (MoleculeNet)](http://sideeffects.embl.de/), SIDER 4.1 (CC BY-NC-SA 4.0, non-commercial), MoleculeNet copy distributed with DeepChem (MIT licence); check the licence before any commercial use. Please cite: Kuhn et al., The SIDER database of drugs and side effects, Nucleic Acids Research 2016; Wu et al., MoleculeNet, Chemical Science 2018.

`python problems/sider/prepare.py data/sider` downloads the data from its official source and
builds the arrays the scorer uses:

X_*.npy: one SMILES string per molecule (text: read it with RDKit or any chemistry tool).
y_*.npy: float32, drugs x 26 organ systems, 1 the drug's label mentions a side effect of that system,
0 it does not. The 27th column of the file, "Product issues", is left out: only 22 drugs carry it, too
few to score. features.txt: the 26 system names. Split by scaffold (split.csv, frozen): drugs sharing
a ring system stay on the same side.

**Metric.** The mean AUROC over the 26 organ systems, higher is better. The mean AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per organ system for every row of `X_test`, 26 columns in the order of `features.txt`.

```python
def predict(X_train, y_train, X_test, systems):
    # X_*: one SMILES string per drug (read it with RDKit, installed)
    # y_train: drugs x 26, 1 the label mentions that organ system
    return scores  # drugs x 26, higher = more likely mentioned
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py sider <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The 26 systems are far from independent: a drug with liver effects often has kidney ones. Learning them together, rather than one forest per system, is the obvious next step.
