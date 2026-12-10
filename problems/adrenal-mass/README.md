# Spot an adrenal mass from the shape of the gland

Adrenal masses turn up by chance on a few percent of abdominal CT scans, and are easy to overlook when the scan was taken for something else. Some make hormones that raise blood pressure or blood sugar. This set shares only the 3D outline of each gland, drawn by an endocrinologist, not the scan itself: can the shape alone tell a normal gland from one with a mass?

**Task.** Train on 1,286 adrenal gland shapes outlined on CT, rank 298 glands of other patients by how likely they carry a mass.

**Kind.** Beat: beat the best score on the board.

**Data.** [AdrenalMNIST3D (MedMNIST+, 64 x 64 x 64 voxels)](https://zenodo.org/records/10519652), CC BY 4.0. [Cureboard page](https://cureboard.org/datasets/medmnist-v2-and-medmnist-18-small-standardised-medical-image-classification). Please cite: Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/adrenal-mass/prepare.py data/adrenal-mass` downloads the data from its official source and
builds the arrays the scorer uses:

Download AdrenalMNIST3D (MedMNIST+, 64 x 64 x 64 voxels) and build the arrays.

3D shapes of 1,584 adrenal glands (left and right of 792 patients, Zhongshan Hospital, Fudan
University), outlined on abdominal CT by an endocrinologist. Only the shape is shared, not the scan.
The split is the official one, by patient. Train: the official train and validation sets (1,286
glands). Test: the official test set (298 glands). X_*.npy: uint8, glands x 64 x 64 x 64 (the shape
mask). y_*.npy: 1 adrenal mass, 0 normal gland.

**Metric.** AUROC on the test set, higher is better. AUPRC is shown too.

**Published score.** 0.839: best AUROC in the MedMNIST v2 paper (ResNet-18 with ACS convolutions, 28 x 28 x 28 voxels).

**What to write.** `solution.py` with one function. It returns one score per row of `X_test`, higher = more likely a mass.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: glands x 64 x 64 x 64, the gland's shape mask, uint8
    # y_train: 1 adrenal mass, 0 normal
    return scores  # one per gland, higher = more likely a mass
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py adrenal-mass <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** Shape measures (volume, thickness of the limbs, surface bumps) may beat raw voxels. A small 3D network is the other road.
