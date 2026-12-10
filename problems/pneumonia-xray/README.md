# Spot pneumonia on a child's chest X-ray

Pneumonia is the first infectious killer of children under five, and a chest X-ray is the usual way to confirm it. Where radiologists are scarce, a reliable first read would help. These X-rays come from children aged one to five in one hospital in Guangzhou.

**Task.** Train on 5,232 chest X-rays, rank 624 others by how likely they show pneumonia.

**Kind.** Beat: beat the best score on the board.

**Data.** [Kermany chest X-rays (PneumoniaMNIST, 128 x 128 pixels)](https://zenodo.org/records/10519652), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/kermany-oct-and-chest-x-ray-dataset-version-3-labelled-retinal-oct-scans). Please cite: Kermany et al., Identifying medical diagnoses and treatable diseases by image-based deep learning, Cell 2018; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/pneumonia-xray/prepare.py data/pneumonia-xray` downloads the data from its official source and
builds the arrays the scorer uses:

Download PneumoniaMNIST (MedMNIST+, 128 x 128 pixels) and build the arrays.

Paediatric chest X-rays (Kermany et al., Guangzhou), pneumonia or normal. Train: the official train
and validation sets (5,232 images). Test: the official test set (624 images). X_*.npy: uint8,
images x 128 x 128 (grey levels). y_*.npy: 1 pneumonia, 0 normal.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely positive (a probability is fine).

```python
def predict(X_train, y_train, X_test, info):
    # X_*: X-rays x 128 x 128, grey levels, uint8
    # y_train: 1 pneumonia, 0 normal
    return scores  # one per X-ray, higher = more likely pneumonia
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py pneumonia-xray <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The test set was labelled apart from the training set, and models trained here are known to be overconfident on it.
