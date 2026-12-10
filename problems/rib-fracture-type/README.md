# Tell the type of a rib fracture on CT

Rib fractures are common after falls and road accidents, and how many there are, and of which type, guides pain care and the watch for lung complications. Reading every rib on a CT is slow and fractures get missed. This problem takes the step after detection: telling the type of a fracture already found. The test scans come from patients the model has never seen.

**Task.** Train on 1,130 rib fractures seen on chest CT, tell whether 240 fractures of other patients are buckle, non-displaced or displaced.

**Kind.** Beat: beat the best score on the board.

**Data.** [RibFrac chest CT (FractureMNIST3D, 64 x 64 x 64 voxels)](https://zenodo.org/records/10519652), CC BY 4.0 for the MedMNIST version; the original RibFrac scans are CC BY-NC 4.0 (non-commercial use, which fits Cureboard). [Cureboard page](https://cureboard.org/datasets/medmnist-v2-and-medmnist-18-small-standardised-medical-image-classification). Please cite: Jin et al., Deep-learning-assisted detection and segmentation of rib fractures from CT scans, eBioMedicine 2020; Yang et al., MedMNIST v2, Scientific Data 2023.

`python problems/rib-fracture-type/prepare.py data/rib-fracture-type` downloads the data from its official source and
builds the arrays the scorer uses:

Download FractureMNIST3D (MedMNIST+, 64 x 64 x 64 voxels) and build the arrays.

Chest CT cubes (64 mm a side) centred on rib fractures, from the RibFrac challenge (Jin et al., 2020).
The split is the official RibFrac one, by CT scan. Train: the official train and validation sets
(1,130 fractures). Test: the official test set (240 fractures). X_*.npy: uint8,
fractures x 64 x 64 x 64 (grey levels). y_*.npy: 0 buckle, 1 non-displaced, 2 displaced.

**Metric.** Accuracy on the test set, higher is better. Macro F1 and Cohen's kappa are shown too.

**Published score.** 0.517: best accuracy in the MedMNIST v2 paper (ResNet-50 with ACS convolutions, 28 x 28 x 28 voxels).

**What to write.** `solution.py` with one function. It returns one score per type for each row of `X_test` (an array fractures x 3); the highest is the predicted type.

```python
def predict(X_train, y_train, X_test, info):
    # X_*: fractures x 64 x 64 x 64, CT grey levels, uint8
    # y_train: 0 buckle, 1 non-displaced, 2 displaced
    return scores  # fractures x 3, the highest is the predicted type
```

**Baseline.** `submissions/cureboard-baseline`, no deep learning on purpose. Start from it:
`python scripts/start.py rib-fracture-type <your-github-handle>-<short-name>`. Need another package (PyTorch,
LightGBM...)? Add a `requirements.txt` to your folder.

**Going further.** The published networks barely pass one correct answer in two: this one is open. The 64-voxel cubes show four times more detail than the 28-voxel ones of the paper.
